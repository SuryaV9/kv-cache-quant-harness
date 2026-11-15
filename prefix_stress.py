"""Shared-prefix prompts and a real prefix-cache TTFT probe.

run_prefix_probe() measures what prefix caching is claimed to deliver: a
lower time-to-first-token (TTFT) when consecutive requests start with the
same tokens. For every turn it times

  no cache : generate over the whole prompt
  cached   : keep the KV cache of the previous request, reuse the part that
             covers the longest common token prefix with the new prompt, and
             run the model only over the remaining tokens

Reuse is by longest common prefix, the way a radix / block prefix cache
works: the first token that differs ends the reusable part. A stable system
prompt is therefore fully reused, while a prompt whose START changes every
turn (a timestamp or request id at the top) reuses nothing.
"""
import copy
import time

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


def make_probe_turns(tokenizer, context_len: int, shared_prefix_tokens: int,
                     num_turns: int, device, prefix_stable: bool = True) -> list:
    """Prompts of exactly context_len tokens: a shared prefix followed by a
    part that is different in every turn.

    prefix_stable=False changes the first tokens of the prefix on each turn.
    Because reuse stops at the first differing token, that turns every
    request into a cache miss.
    """
    base_prefix = make_shared_prefix(tokenizer, shared_prefix_tokens, device)
    rest_len = context_len - shared_prefix_tokens
    turns = []
    for t in range(num_turns):
        prefix = base_prefix.clone()
        if not prefix_stable:
            prefix[0, :4] = (prefix[0, :4] + t + 1) % 1000
        text = f"Request {t + 1}: summarise item {t + 1} of the report and list point {t + 1}. "
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        reps = (rest_len // ids.shape[1]) + 1
        rest = ids.repeat(1, reps)[:, :rest_len]
        turns.append(torch.cat([prefix, rest], dim=1))
    return turns


def _common_prefix_len(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(a.shape[0], b.shape[0])
    differs = (a[:n] != b[:n]).nonzero()
    return n if differs.numel() == 0 else int(differs[0])


def run_prefix_probe(model, tokenizer, context_len: int, shared_prefix_tokens: int,
                     num_turns: int = 8, prefix_stable: bool = True) -> dict:
    """TTFT with and without prefix reuse over num_turns requests.

    The cached time includes copying and trimming the stored cache, so it is
    the full cost of serving the request from the cache. Turn 1 has nothing
    to reuse and is left out of the means.
    """
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    turns = make_probe_turns(tokenizer, context_len, shared_prefix_tokens, num_turns,
                             device, prefix_stable)

    def sync():
        if on_cuda:
            torch.cuda.synchronize()

    def first_token(ids, cache=None):
        kwargs = {"max_new_tokens": 1, "do_sample": False, "return_dict_in_generate": True}
        if cache is not None:
            kwargs["past_key_values"] = cache
        sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, **kwargs)
        sync()
        return time.perf_counter() - t0, out

    first_token(turns[0])   # warmup, not timed

    stored_ids, stored_cache = None, None
    rows = []
    for t, ids in enumerate(turns):
        cold_s, cold = first_token(ids)

        sync()
        t0 = time.perf_counter()
        reused, cache = 0, None
        if stored_cache is not None:
            # at least one token must be left for the model to run on
            reused = min(_common_prefix_len(stored_ids[0], ids[0]), ids.shape[1] - 1)
            if reused > 0:
                cache = copy.deepcopy(stored_cache)
                # Drop everything after the common prefix. A negative count
                # ("remove this many tokens from the end") is the form every
                # transformers version accepts.
                extra = cache.get_seq_length() - reused
                if extra > 0:
                    cache.crop(-extra)
        sync()
        lookup_s = time.perf_counter() - t0
        warm_s, warm = first_token(ids, cache)

        stored_ids, stored_cache = ids, warm.past_key_values
        rows.append({
            "turn": t + 1,
            "context": ids.shape[1],
            "reused_tokens": reused,
            "ttft_no_cache_s": round(cold_s, 4),
            "ttft_cached_s": round(lookup_s + warm_s, 4),
            "same_first_token": bool((cold.sequences[0, -1] == warm.sequences[0, -1]).item()),
        })

    later = rows[1:] or rows
    no_cache = sum(r["ttft_no_cache_s"] for r in later) / len(later)
    cached = sum(r["ttft_cached_s"] for r in later) / len(later)
    return {
        "context": context_len,
        "shared_prefix_tokens": shared_prefix_tokens,
        "prefix_stable": prefix_stable,
        "num_turns": num_turns,
        "mean_reused_tokens": round(sum(r["reused_tokens"] for r in later) / len(later), 1),
        "mean_ttft_no_cache_s": round(no_cache, 4),
        "mean_ttft_cached_s": round(cached, 4),
        "ttft_speedup": round(no_cache / cached, 2) if cached > 0 else None,
        "same_first_token_all_turns": all(r["same_first_token"] for r in rows),
        "turns": rows,
    }
