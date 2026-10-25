"""Minimal Needle-in-a-Haystack quality check."""
import torch

NEEDLES = [
    {
        "haystack": "The secret code is ALPHA-7741. " * 150,
        "needle": "ALPHA-7741",
        "question": "What is the secret code?",
    },
    {
        "haystack": "Remember the password: QuantumLeap99. " * 150,
        "needle": "QuantumLeap99",
        "question": "What is the password?",
    },
    {
        "haystack": "The meeting is at 14:30 in room 402. " * 150,
        "needle": "14:30",
        "question": "What time is the meeting?",
    },
    {
        "haystack": "Project budget is 250000 dollars. " * 150,
        "needle": "250000",
        "question": "What is the project budget?",
    },
    {
        "haystack": "The CEO's favorite color is teal. " * 150,
        "needle": "teal",
        "question": "What is the CEO's favorite color?",
    },
]

def score_niah(model, tokenizer, dtype: str, cache_backend: str = "hqq", max_new_tokens: int = 16):
    """Return fraction of needles correctly recalled (0.0–1.0)."""
    if not NEEDLES:
        return None

    correct = 0
    device = next(model.parameters()).device

    for ex in NEEDLES:
        prompt = ex["haystack"] + "\nQuestion: " + ex["question"] + "\nAnswer:"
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

        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if ex["needle"].lower() in text.lower():
            correct += 1

    return round(correct / len(NEEDLES), 3)