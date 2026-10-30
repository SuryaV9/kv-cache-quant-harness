"""Model loading and generation. GPU-agnostic, supports real batching."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import QUANT_LEVELS

def load_model(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer

def make_prompt(tokenizer, n_tokens, batch_size, device):
    base = "The quick brown fox jumps over the lazy dog. "
    ids = tokenizer(base, return_tensors="pt").input_ids
    reps = (n_tokens // ids.shape[1]) + 1
    single = ids.repeat(1, reps)[:, :n_tokens]
    batched = single.repeat(batch_size, 1)
    return batched.to(device)

def generate(model, tokenizer, context_len: int, dtype: str, max_new_tokens: int,
             batch_size: int = 1, cache_backend: str = "hqq"):
    device = next(model.parameters()).device
    inputs = make_prompt(tokenizer, context_len, batch_size, device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if dtype.lower() in QUANT_LEVELS:
        gen_kwargs["cache_implementation"] = "quantized"
        gen_kwargs["cache_config"] = {
            "backend": cache_backend,
            "nbits": QUANT_LEVELS[dtype.lower()],
        }

    with torch.no_grad():
        model.generate(inputs, **gen_kwargs)