"""Shared prompt, model loading, generation and JSON parsing.
The SAME prompt and decoding settings are used for the base model and the adapted model."""
import json

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = """You extract order details from noisy Hinglish WhatsApp messages sent to a textile distributor.
Reply with ONE JSON object and nothing else. It must have exactly these 5 keys:
"item": fabric name, lowercase English, spelling corrected (e.g. "poly cotton"), or null
"quantity": a number (not a string), or null
"unit": one of "m", "kg", "pcs", "rolls", or null  (meter/mtr = m; kilo = kg; piece/nag = pcs; roll/than = rolls)
"color": lowercase English colour name (neela = blue, laal = red, ...), or null
"intent": one of "order", "price_check", "availability", "other"
Rules: use null for anything the message does not state; unit is null if quantity is null; if the message asks for the rate/price, intent is "price_check"."""

# decoding settings used for BOTH models (greedy, deterministic)
GEN_KWARGS = dict(do_sample=False, max_new_tokens=100, repetition_penalty=1.0)


def build_messages(message):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]


def load_base(model_id=MODEL_ID):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda")
    model.eval()
    return model, tok


def load_adapted(adapter_dir, model_id=MODEL_ID):
    from peft import PeftModel
    model, tok = load_base(model_id)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tok


def generate(model, tok, message):
    import torch
    prompt = tok.apply_chat_template(build_messages(message), tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, pad_token_id=tok.pad_token_id or tok.eos_token_id, **GEN_KWARGS)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def parse_json(text):
    """First JSON object found in the text (tolerates ```json fences / extra prose). None if invalid."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None
