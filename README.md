# Jargon Slayer SLM

Can a small open model (Qwen2.5-1.5B-Instruct + LoRA) turn a noisy Hinglish WhatsApp message from a textile distributor's customer into a reliable JSON record?

> Everything marked **[[FILL]]** is for me to complete from my real runs. Nothing in this README is a placeholder result.

**Result (20 unseen test messages, exact match):** base **[[FILL]]%** vs LoRA-adapted **[[FILL]]%** -> [[one-sentence conclusion]].
Raw outputs: [`results/predictions_base.jsonl`](results/predictions_base.jsonl), [`results/predictions_adapted.jsonl`](results/predictions_adapted.jsonl). Scores: [`results/scores.json`](results/scores.json).

---

## Research & Experimentation Log

### 1. GPU & stack
- GPU actually used: **Tesla T4, 15360 MiB** (free Colab). Driver 580.82.07, CUDA 13.0, run on 8 Dec 2026.
- Libraries: Python [[FILL]], torch [[FILL]], transformers [[FILL]], peft [[FILL]], accelerate [[FILL]] (copied from cell 1 of [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb)).
- Precision: base weights fp16, LoRA weights trained in fp32 with fp16 mixed precision (a T4 has no bf16).

### 2. Dataset
- **200 synthetic Hinglish messages**, made by [`src/make_data.py`](src/make_data.py) (seed 42) from **14 template families**. Variation: Hinglish words (neela = blue), spelling typos in fabric/colour/filler words, units (`m, mtr, meter, kg, kilo, pcs, nag, roll, than`), missing fields, prefixes (`bhai`, `sir`), emoji, casing, and 4 intents.
- **No LLM wrote the messages or labels.** They come from my templates, so the generator label is known by construction. I still checked them: [`src/check_labels.py`](src/check_labels.py) confirms every non-null value is visible in the message and every null field is truly absent -> [`results/label_check.txt`](results/label_check.txt) ([[FILL: N]] problems found out of 150) and I read 15 random rows myself.
- **Hand labels: 50.** I labelled 50 messages myself in [`data/handlabel_todo.csv`](data/handlabel_todo.csv) before looking at the generator's labels. 20 of them are the **test set**; 30 go into training. My labels differed from the generator on **[[FILL: N]]** messages; what I found: [[FILL]].
- **Split** ([`data/splits_manifest.json`](data/splits_manifest.json)): 180 train (30 hand + 150 synthetic) / 20 test. Test uses 4 template families (F7, F11, F12, F13) that **never appear in training**, so the test measures new phrasings, not memorised templates. `build_splits.py` asserts there is no family overlap. The test set was never used to choose any hyperparameter. **[[FILL: say honestly if this stays true]]**
- Known limit: test messages come from the same generator "style" as training, so this measures generalisation to unseen templates, not to real customers.

### Schema (used for every label)
```json
{"item": "poly cotton", "quantity": 500, "unit": "m", "color": "blue", "intent": "price_check"}
```
- All 5 keys always present. A field the message does not state is `null`. Do not guess.
- `quantity`: number or `null`. `unit`: `m`, `kg`, `pcs`, `rolls` or `null`; `null` if no unit is written, and always `null` when quantity is `null`.
- Unit mapping: meter/mtr/metre -> `m`; kilo -> `kg`; piece/nag -> `pcs`; roll/than -> `rolls`.
- `item`, `color`: lowercase English, spelling corrected (`neela` -> `blue`, `navy` -> `navy blue`).
- `intent`: `order` (wants it sent/bought), `price_check` (asks rate/price, even if they also say "chahiye"), `availability` (asks about stock), `other` (payment, delivery, thanks; all other fields `null`).
- The brief's example JSON has no `unit` key. I added it because the brief says to define units.

### 3. Model choice
- **Base:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), licence **Apache-2.0** [[FILL: confirm on the model page]]. Why: small enough for a free T4, instruction-tuned so it can follow the prompt zero-shot, so the base model is a fair opponent.
- **Method: LoRA** (not QLoRA, not full tuning). 1.5B in fp16 is about 3 GB, so it fits on a T4 without 4-bit quantisation; full tuning would not fit comfortably and 180 examples would overfit it.
- **Weights changed:** only LoRA adapter matrices on `q,k,v,o,gate,up,down` projections, r=16, alpha=32, dropout 0.05 -> **[[FILL]] trainable parameters** (see `results/train_log_main.json`). Base weights frozen.
- **Hyperparameters (chosen by me):** lr 2e-4, 3 epochs, batch 8, cosine schedule, warmup 10%, max length 384, seed 42. Loss only on the JSON answer tokens. Why I chose these: [[FILL in your own words]].
- **Same prompt for both models:** [`SYSTEM_PROMPT` in src/common.py](src/common.py). Greedy decoding, `max_new_tokens=100`, `repetition_penalty=1.0` for both.

### 4. Failed run
[[FILL with what REALLY happened. Pick the true one.]]
- Which setting caused trouble: [[e.g. lr / epochs / an error message / output never stops]]
- What I saw: [[paste the loss curve or error text; link `results/train_log_<run>.json` or the notebook cell]]
- What I changed and why: [[...]]
- *If nothing failed, I ran a deliberate experiment instead and I say so here:* `python src/train_lora.py --run-name lr2e-3 --lr 2e-3 --epochs 3`, then `python src/run_eval.py --adapter adapter_lr2e-3 --tag _lr2e-3`.

### 5. Evaluation
| Model | Exact match | Invalid JSON | Missing field | Wrong value |
|---|---|---|---|---|
| Base Qwen2.5-1.5B-Instruct | [[FILL]]/20 | [[ ]] | [[ ]] | [[ ]] |
| + LoRA adapter | [[FILL]]/20 | [[ ]] | [[ ]] | [[ ]] |

- Exact match (%) = 100 x fully correct records / 20. Invalid JSON, a missing or extra key, a wrong type or a wrong value scores zero. Key order and spacing are ignored. The scorer accepts JSON inside ```` ```json ```` fences (this favours the base model, which often adds them). Code: [`src/score.py`](src/score.py).
- Raw outputs: `results/predictions_base.jsonl`, `results/predictions_adapted.jsonl`. Re-score: `python src/score.py results/predictions_base.jsonl results/predictions_adapted.jsonl`.
- **Errors that remain:** [[FILL: look at the failures printed by score.py. Which field? Which message? Why do you think so?]]
- **One traced failure:** input `[[message]]` -> output `[[raw output]]` -> expected `[[gold]]`. Cause: [[FILL]].
- **Caveat:** 20 test messages means one message = 5 points. A small gap is not strong evidence.

---

## AI assistance
- **Tool:** Claude (Anthropic). It drafted the boilerplate: `src/make_data.py`, `check_labels.py`, `build_splits.py`, `train_lora.py`, `run_eval.py`, `score.py`, `infer.py`, the Colab notebook and the README skeleton.
- **What I did myself:** [[FILL: e.g. hand-labelled 50 messages, read every disagreement, picked/changed hyperparameters, ran training and evaluation, wrote the conclusion]].
- **One decision I made, with the evidence I checked:** [[FILL: e.g. "I changed X because Y; evidence: link"]].

## Reproduce
```bash
git clone https://github.com/[[YOUR_GITHUB_USERNAME]]/jargon-slayer-slm && cd jargon-slayer-slm
pip install -r requirements.txt                      # on a Colab T4
python src/make_data.py --seed 42                    # (already run; regenerates data/)
python src/build_splits.py                           # needs my filled data/handlabel_todo.csv
python src/check_labels.py
python src/train_lora.py --run-name main             # saves adapter/
python src/run_eval.py                               # base vs adapted, writes results/
python src/infer.py "bhai 500m poly cotton blue chahiye kal tak, rate kya hai?" --compare
```
Or open [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) in Colab (T4 runtime). The trained adapter is in [`adapter/`](adapter/) (about 37 MB, fp16) and loads with `PeftModel.from_pretrained(base, "adapter")`.

## Repo map
`src/` code | `data/` splits, hand labels, manifest | `adapter/` LoRA adapter | `results/` predictions, scores, training log | `notebooks/` Colab run | Report PDF: [[link]] | Loom: [[link]]
