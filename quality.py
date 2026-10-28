"""Needle-in-a-Haystack with context length and position control."""
import torch

BASE_NEEDLES = [
    {"needle": "ALPHA-7741", "question": "What is the secret code?"},
    {"needle": "QuantumLeap99", "question": "What is the password?"},
    {"needle": "14:30", "question": "What time is the meeting?"},
    {"needle": "250000", "question": "What is the project budget?"},
    {"needle": "teal", "question": "What is the CEO's favorite color?"},
]

def build_prompt(needle_info, context_len_tokens, position="late", tokenizer=None):
    """position: 'early' or 'late'"""
    filler = "This is filler text for the haystack. "
    # rough token estimate
    filler_ids = tokenizer(filler, return_tensors="pt").input_ids.shape[1]
    repeats = max(1, context_len_tokens // filler_ids)

    if position == "early":
        text = f"The key fact is {needle_info['needle']}. " + filler * repeats
    else:  # late
        text = filler * repeats + f" The key fact is {needle_info['needle']}. "

    prompt = text + f"\nQuestion: {needle_info['question']}\nAnswer:"
    return prompt

def score_niah(model, tokenizer, dtype: str, context_len: int = 2048,
               position: str = "late", cache_backend: str = "hqq",
               max_new_tokens: int = 16):
    correct = 0
    device = next(model.parameters()).device

    for info in BASE_NEEDLES:
        prompt = build_prompt(info, context_len, position, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if dtype.lower() in ("int8", "int4"):
            nbits = 8 if dtype.lower() == "int8" else 4
            gen_kwargs["cache_implementation"] = "quantized"
            gen_kwargs["cache_config"] = {"backend": cache_backend, "nbits": nbits}

        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)

        answer = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        if info["needle"].lower() in answer.lower():
            correct += 1

    return round(correct / len(BASE_NEEDLES), 3)