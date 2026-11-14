"""Multi-turn / shared-prefix prompt generation for stress-testing prefix caching claims."""

import torch
from transformers import PreTrainedTokenizer

def make_shared_prefix(tokenizer: PreTrainedTokenizer, n_tokens: int, device) -> torch.Tensor:
    """Build a long, stable system-style prefix."""
    base = (
        "You are a helpful assistant. Follow these instructions carefully. "
        "Always answer concisely. System context: The project uses quantized KV cache "
        "for memory efficiency. Additional background information follows. "
    )
    ids = tokenizer(base, return_tensors="pt").input_ids
    reps = (n_tokens // ids.shape[1]) + 1
    return ids.repeat(1, reps)[:, :n_tokens].to(device)

def make_multiturn_batch(
    tokenizer: PreTrainedTokenizer,
    shared_prefix_tokens: int,
    turn_tokens: int,
    num_turns: int,
    batch_size: int,
    device,
    prefix_stable: bool = True,
) -> list:
    """
    Returns a list of input tensors (one per turn) suitable for sequential generation.
    If prefix_stable=False, the shared prefix is mutated each turn (low reuse).
    """
    base_prefix = make_shared_prefix(tokenizer, shared_prefix_tokens, device)
    turns = []
    for t in range(num_turns):
        if prefix_stable:
            prefix = base_prefix
        else:
            # Mutate a few tokens so the prefix hash changes
            prefix = base_prefix.clone()
            if prefix.numel() > 10:
                prefix[0, -5:] = (prefix[0, -5:] + t + 1) % 1000

        user = f" Turn {t+1}: What is the capital of France? "
        user_ids = tokenizer(user, return_tensors="pt").input_ids.to(device)
        # Truncate or pad user part to roughly turn_tokens
        if user_ids.shape[1] > turn_tokens:
            user_ids = user_ids[:, :turn_tokens]
        combined = torch.cat([prefix, user_ids], dim=1)
        batched = combined.repeat(batch_size, 1)
        turns.append(batched)
    return turns
