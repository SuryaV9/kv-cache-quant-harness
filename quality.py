"""Needle-in-a-Haystack with context/position control and optional detailed traces."""
import torch

BASE_NEEDLES = [
    {"needle": "42", "question": "What is the secret number?"},
    {"needle": "Paris", "question": "What city was mentioned?"},
    {"needle": "blue", "question": "What color was stated?"},
    {"needle": "7", "question": "How many days were mentioned?"},
    {"needle": "Apollo", "question": "What is the project name?"},
]

def build_prompt(needle_info, context_len_tokens, position="late", tokenizer=None):
    filler = "The weather is mild and the sky is clear. "
    filler_ids = tokenizer(filler, return_tensors="pt").input_ids.shape[1]
    repeats = max(1, context_len_tokens // max(filler_ids, 1))

    fact = f"Remember this exactly: the answer is {needle_info['needle']}. "
    if position == "early":
        text = fact + filler * repeats
    else:
        text = filler * repeats + fact

    prompt = (
        text
        + "\n\nAnswer the question with only the exact value. Do not explain.\n"
        + f"Question: {needle_info['question']}\nAnswer:"
    )
    return prompt

def score_niah(model, tokenizer, dtype: str, context_len: int = 2048,
               position: str = "late", cache_backend: str = "hqq",
               max_new_tokens: int = 24, return_details: bool = False):
    """
    Returns quality score in [0, 1].
    If return_details=True, also returns a list of per-needle dicts.
    """
    correct = 0
    details = []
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

        hit = info["needle"].lower() in answer.lower()
        if hit:
            correct += 1

        details.append({
            "dtype": dtype,
            "context": context_len,
            "position": position,
            "question": info["question"],
            "expected": info["needle"],
            "output": answer,
            "correct": hit,
        })

    score = round(correct / len(BASE_NEEDLES), 3)
    if return_details:
        return score, details
    return score