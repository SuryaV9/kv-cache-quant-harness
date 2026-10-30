"""Needle-in-a-Haystack with short-answer forcing and detailed traces.

Needles span three difficulty tiers so a score of 1.0 means more than "the
model can copy a short token back out":
  - recall      — a short literal value stated directly ("the answer is 42").
  - multiword   — a multi-word literal value, harder to reproduce exactly.
  - reasoning   — the fact states inputs to a simple calculation; the needle
    (expected answer) is never written in the context, so the model must
    actually compute it from the retrieved facts, not just copy a string.
"""
import torch

from config import QUANT_LEVELS

BASE_NEEDLES = [
    # --- recall: short literal value stated directly ---
    {"needle": "42", "question": "What is the secret number?", "category": "recall"},
    {"needle": "Paris", "question": "What city was mentioned?", "category": "recall"},
    {"needle": "blue", "question": "What color was stated?", "category": "recall"},
    {"needle": "7", "question": "How many days were mentioned?", "category": "recall"},
    {"needle": "ZX-999", "question": "What is the special code?", "category": "recall"},

    # --- multiword: longer literal value, harder to reproduce exactly ---
    {"needle": "blue whale", "category": "multiword",
     "fact": "Remember this exactly: the rare animal spotted was a blue whale.",
     "question": "What animal was mentioned?"},
    {"needle": "Mount Kilimanjaro", "category": "multiword",
     "fact": "Remember this exactly: the mountain they climbed was Mount Kilimanjaro.",
     "question": "What mountain was mentioned?"},

    # --- reasoning: the answer is never stated verbatim; it must be computed ---
    {"needle": "55", "category": "reasoning",
     "fact": "Remember this exactly: the first number is 17 and the second number is 38.",
     "question": "What is the sum of the first number and the second number?"},
    {"needle": "12", "category": "reasoning",
     "fact": "Remember this exactly: there were 20 apples and 8 of them were eaten.",
     "question": "How many apples are left?"},
]

POSITIONS = ("early", "middle", "late")


def build_prompt(needle_info, context_len_tokens, position="late", tokenizer=None):
    filler = "The weather is mild and the sky is clear. "
    filler_ids = tokenizer(filler, return_tensors="pt").input_ids.shape[1]
    repeats = max(1, context_len_tokens // max(filler_ids, 1))

    fact = needle_info.get("fact", f"Remember this exactly: the answer is {needle_info['needle']}. ")

    if position == "early":
        text = fact + filler * repeats
    elif position == "middle":
        half = repeats // 2
        text = filler * half + fact + filler * (repeats - half)
    else:  # "late"
        text = filler * repeats + fact

    prompt = (
        text
        + "\n\nReply with only the exact answer value. No other words.\n"
        + f"Question: {needle_info['question']}\nAnswer:"
    )
    return prompt

def score_niah(model, tokenizer, dtype: str, context_len: int = 2048,
               position: str = "late", cache_backend: str = "hqq",
               max_new_tokens: int = 8, return_details: bool = False,
               needles: list = None, batch_size: int = 1):
    """batch_size repeats each needle's prompt into a batch of identical rows
    before generating, so the quality sweep exercises the same memory profile
    (and the same OOM behavior) as the systems sweep at that batch size,
    instead of silently always running at batch=1 regardless of cfg.batch_sizes.
    Every row is identical, so only row 0 is scored."""
    needles = needles if needles is not None else BASE_NEEDLES
    correct = 0
    details = []
    device = next(model.parameters()).device

    for info in needles:
        prompt = build_prompt(info, context_len, position, tokenizer)
        single_ids = tokenizer(prompt, return_tensors="pt").input_ids
        input_ids = single_ids.repeat(batch_size, 1).to(device)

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
            out = model.generate(input_ids, **gen_kwargs)

        answer = tokenizer.decode(
            out[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()

        hit = info["needle"].lower() in answer.lower()
        if hit:
            correct += 1

        details.append({
            "dtype": dtype,
            "context": context_len,
            "position": position,
            "category": info.get("category", "recall"),
            "question": info["question"],
            "expected": info["needle"],
            "output": answer,
            "correct": hit,
        })

    score = round(correct / len(needles), 3)
    if return_details:
        return score, details
    return score


def score_niah_positions(model, tokenizer, dtype: str, context_len: int = 2048,
                          cache_backend: str = "hqq", positions=POSITIONS,
                          max_new_tokens: int = 8, return_details: bool = False,
                          needles: list = None, batch_size: int = 1):
    """Run score_niah at each position (default early/middle/late) and return
    both the per-position scores and their mean.

    Quantization error accumulates with sequence length, so an early needle
    in a long context is the hardest case — sweeping positions separately
    (rather than only "late", as the original harness did) surfaces that
    degradation instead of averaging it away.

    Returns {"early": s, "middle": s, "late": s, "mean": m} by default, or
    (that dict, all_details) if return_details=True.
    """
    scores = {}
    all_details = []
    for pos in positions:
        if return_details:
            s, details = score_niah(model, tokenizer, dtype, context_len=context_len,
                                     position=pos, cache_backend=cache_backend,
                                     max_new_tokens=max_new_tokens, return_details=True,
                                     needles=needles, batch_size=batch_size)
            all_details.extend(details)
        else:
            s = score_niah(model, tokenizer, dtype, context_len=context_len,
                            position=pos, cache_backend=cache_backend,
                            max_new_tokens=max_new_tokens, needles=needles,
                            batch_size=batch_size)
        scores[pos] = s
    scores["mean"] = round(sum(scores[p] for p in positions) / len(positions), 3)
    if return_details:
        return scores, all_details
    return scores
