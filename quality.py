"""Needle-in-a-Haystack with reliable baseline prompting."""
import torch

BASE_NEEDLES = [
    {"needle": "42", "question": "What is the secret number?"},
    {"needle": "Paris", "question": "What city was mentioned as the capital?"},
    {"needle": "blue", "question": "What color was stated?"},
    {"needle": "7", "question": "How many days were mentioned?"},
    {"needle": "Apollo", "question": "What is the project name?"},
]

def build_prompt(needle_info, context_len_tokens, position="late", tokenizer=None):
    filler = "The weather is mild and the sky is clear. "
    filler_ids = tokenizer(filler, return_tensors="pt").input_ids.shape[1]
    repeats = max(1, context_len_tokens // max(filler_ids, 1))

    fact = f"The important fact is that the answer is {needle_info['needle']}. "
    if position == "early":
        text = fact + filler * repeats
    else:
        text = filler * repeats + fact

    prompt = (
        text
        + "\n\nBased only on the text above, answer with the exact fact and nothing else.\n"
        + f"Question: {needle_info['question']}\nAnswer:"
    )
    return prompt

def score_niah(model, tokenizer, dtype: str, context_len: int = 2048,
               position: str = "late", cache_backend: str = "hqq",
               max_new_tokens: int = 32):
    correct = 0
    device = next(model.parameters()).device

    for info in BASE_NEEDLES:
        prompt = build_prompt(info, context_len, position, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if dtype.lower() in ("int8", "int4"):
            nbits = 8 if dtype.lower() == "int8" else 4
            gen_kwargs["cache_implementation"] = "quantized"
            gen_kwargs["cache_config"] = {
                "backend": cache_backend,
                "nbits": nbits,
            }

        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)

        answer = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        if info["needle"].lower() in answer.lower():
            correct += 1

    return round(correct / len(BASE_NEEDLES), 3)