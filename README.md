# Jargon Slayer SLM

**A parameter-efficient fine-tuning experiment for converting noisy Hinglish textile-business WhatsApp messages into structured JSON.**

## 1. Problem

Textile-business messages often contain informal Hinglish, spelling variations, abbreviations and mixed units. This project tests whether a small instruction-tuned language model can convert such messages into a consistent JSON schema.

**Example**

Input:
`bhai 500 m blue poly cotton ka rate btao`

Expected output:
```json
{
  "item": "poly cotton",
  "quantity": 500,
  "unit": "m",
  "color": "blue",
  "intent": "price_check"
}
```

Every prediction contains five keys: `item`, `quantity`, `unit`, `color`, and `intent`. Missing values are represented by `null`.

## 2. Main result

**Exact match on 20 held-out messages from template families absent from training:**

| Model | Exact matches | Exact-match accuracy |
|---|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 8/20 | 40% |
| Qwen2.5-1.5B-Instruct + LoRA | 15/20 | 75% |

The LoRA-adapted model improved exact-match accuracy by **35 percentage points**, producing seven additional fully correct predictions.

This is a preliminary result on a small synthetic test set, not evidence of production readiness.

Raw predictions:
- `results/predictions_base_main.jsonl`
- `results/predictions_adapted_main.jsonl`
- `results/scores_main.json`

## 3. Dataset and annotation

- **200 messages:** 50 hand-labelled examples and 150 synthetic examples.
- **Training:** 180 examples (30 hand-labelled + 150 synthetic).
- **Test:** 20 hand-labelled examples.
- Synthetic messages were generated using manually designed templates and their labels were known by construction. No LLM generated the messages or their labels.
- `src/check_labels.py` checked all 150 synthetic rows and found **0 problems**. I also manually reviewed 15 random rows.

### Annotation disagreements

My hand labels differed from the generator labels on three messages: `msg_096`, `msg_102`, and `msg_168`. These involved the term `thaan`: the schema maps `thaan` to `rolls`, while my hand labels had `unit: null`. I retained the hand labels rather than silently changing them. This is an annotation consistency limitation, and `msg_168` is part of the test set.

See `data/handlabel_todo.csv` and `results/label_check.txt`.

## 4. Data split and leakage control

The split is recorded in `data/splits_manifest.json`.

The 20 test messages belong to four template families: F7, F11, F12 and F13. These families do not appear in training. The split-building script checks for family overlap.

The test set was kept separate from training and was not used to select hyperparameters. The result therefore measures performance on held-out template families from the same synthetic generation process; it does **not** establish generalisation to real customer conversations.

## 5. Model and training

**Base model:** [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).

I chose this model because it is relatively small, instruction-tuned and practical to fine-tune on a free T4 GPU.

**Fine-tuning method:** LoRA using PEFT. Base model weights were frozen; only adapter parameters were trained.

| Setting | Successful run |
|---|---|
| Learning rate | 2e-4 |
| Epochs | 3 |
| Batch size | 1 |
| Maximum sequence length | 320 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Scheduler | Cosine |
| Warmup ratio | 0.1 |
| Seed | 42 |
| Precision | FP16 |
| Trainable parameters | 18,464,768 (about 1.182% of total parameters) |

The first attempt with batch size 8 ran out of GPU memory. I reran training with batch size 1 and maximum sequence length 320. The successful run completed 540 steps across three epochs, with final training loss **0.02884**.

The training code masks the prompt tokens from the loss, so loss is calculated on the JSON answer tokens.

### Runtime environment

Successful run environment:
- GPU: NVIDIA T4
- Python: 3.13.16
- PyTorch: 2.14.1
- Transformers: 4.57.6
- PEFT: 0.22.0
- Accelerate: 1.16.0

## 6. Evaluation

Evaluation used the same 20 held-out test examples for both models.

| Metric | Base model | LoRA-adapted |
|---|---:|---:|
| Exact match | 40% | 75% |
| Item accuracy | 75% | 100% |
| Quantity accuracy | 100% | 100% |
| Unit accuracy | 75% | 95% |
| Color accuracy | 75% | 95% |
| Intent accuracy | 85% | 80% |

The fine-tuned model improved item, unit and color extraction. Intent accuracy decreased from 85% to 80%, showing that the overall exact-match improvement did not mean every field improved.

### Errors that remain

The adapted model made five non-exact predictions:

- `msg_006`: classified a price question as `order`.
- `msg_019`: missed the colour `orange`.
- `msg_124`: classified a price question as `order`.
- `msg_155`: classified a price question as `order`.
- `msg_168`: classified a price question as `order` and predicted `rolls` where the hand label says `null`.

Four of the five errors involve intent classification. This suggests that distinguishing price enquiries from actual orders remains a weakness.

### Example error analysis

Input:
`10 roll viscos kitne ka paedga 🙏`

The base model predicted the item as `visco`, while the adapted model correctly normalized it to `viscose`. However, the adapted model still predicted `order` instead of the expected `price_check`.

This illustrates an improvement in noisy item-name normalization alongside a remaining intent-classification error.

Because the test set contains only 20 examples, each example changes exact-match accuracy by five percentage points. The result should be interpreted cautiously.

## 7. Research and experimentation log

1. Created a fixed JSON schema for item, quantity, unit, color and intent.
2. Prepared 50 hand-labelled messages and 150 synthetic messages.
3. Checked synthetic labels and reviewed a sample manually.
4. Built a split with 180 training examples and 20 held-out examples from unseen template families.
5. Evaluated the base instruction model.
6. Attempted training with batch size 8; the run encountered GPU out-of-memory.
7. Reduced batch size to 1 and maximum sequence length to 320.
8. Completed three epochs of LoRA fine-tuning.
9. Evaluated the adapted model on the same held-out test set.
10. Compared exact match and field-level accuracy and inspected remaining errors.

## 8. Limitations and next experiments

- The dataset is small and synthetic; real business conversations may contain language patterns not represented here.
- Unseen template families are not the same as unseen real-world language.
- Three hand-label disagreements show that annotation rules need stricter consistency.
- Intent classification remains the main weakness in the adapted model.
- The 20-example test set is too small for a strong generalisation claim.

Useful next experiments would include collecting consented real-world examples, improving annotation guidelines, expanding the held-out test set, and evaluating more examples specifically designed to distinguish `price_check` from `order`.

## 9. Reproducibility

Clone the repository:

```bash
git clone https://github.com/vrushalishrianantsavant23-cmyk/jargon-slayer-slm.git
cd jargon-slayer-slm
pip install -r requirements.txt
```

Train the adapter:

```bash
python src/train_lora.py --run-name main --batch 1 --max-len 320
```

Run evaluation:

```bash
python src/run_eval.py --adapter adapter --tag _main
```

The repository includes the data splits, training and evaluation scripts, saved LoRA adapter, predictions and training/evaluation logs.

## 10. Work and assistance disclosure

I prepared and reviewed the hand-labelled examples, examined annotation disagreements, made the training configuration decisions, ran the training and evaluation experiments, and analysed the model's errors. AI assistance was used for boilerplate coding support; I reviewed and ran the project code and report claims against the experiment outputs.

---

**Project:** Jargon Slayer SLM  
**Base model:** Qwen2.5-1.5B-Instruct  
**Fine-tuning:** LoRA  
**Primary evaluation:** Exact match on 20 held-out examples
