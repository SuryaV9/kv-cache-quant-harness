"""Model loading, generation, and precise timing helpers.

Public API
----------
load_model(model_id)
    Load any Hugging Face causal LM (Hub id or local path).

generate(...)
    Run generation with optional NVTX phase markers.

generate_with_events(...)
    CUDA-event timing for prefill / decode / TTFT / ITL.

snapshot_memory(tag)
    torch.cuda.memory_stats() snapshot (allocated, reserved, peak, OOMs).

generate_with_events_and_memory(...)
    Combined timing + memory before/after.
"""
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
             batch_size: int = 1, cache_backend: str = "hqq",
             mark_phases: bool = True):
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

    # NVTX phase markers (visible in nsys / ncu / PyTorch profiler)
    if mark_phases and device.type == "cuda":
        torch.cuda.nvtx.range_push(f"generate_{dtype}_ctx{context_len}")

    with torch.no_grad():
        if mark_phases and device.type == "cuda" and max_new_tokens > 1:
            # Prefill marker (first token)
            torch.cuda.nvtx.range_push("prefill")
            model.generate(inputs, max_new_tokens=1, do_sample=False,
                           **{k: v for k, v in gen_kwargs.items() if k != "max_new_tokens"})
            torch.cuda.nvtx.range_pop()
            # Decode marker (remaining tokens)
            torch.cuda.nvtx.range_push("decode")
            model.generate(inputs, **gen_kwargs)
            torch.cuda.nvtx.range_pop()
        else:
            model.generate(inputs, **gen_kwargs)

    if mark_phases and device.type == "cuda":
        torch.cuda.nvtx.range_pop()


def generate_with_events(model, tokenizer, context_len: int, dtype: str,
                         max_new_tokens: int = 32, cache_backend: str = "hqq"):
    """
    Precise GPU-side timing using CUDA events.
    Returns prefill_ms, decode_ms, ttft_ms, itl_ms.
    """
    device = next(model.parameters()).device
    if device.type != "cuda":
        # Fallback for CPU
        return {"prefill_ms": 0, "decode_ms": 0, "ttft_ms": 0, "itl_ms": 0, "note": "cpu"}

    inputs = make_prompt(tokenizer, context_len, 1, device)
    gen_kwargs = {"do_sample": False}
    if dtype.lower() in QUANT_LEVELS:
        gen_kwargs["cache_implementation"] = "quantized"
        gen_kwargs["cache_config"] = {
            "backend": cache_backend,
            "nbits": QUANT_LEVELS[dtype.lower()],
        }

    prefill_start = torch.cuda.Event(enable_timing=True)
    prefill_end = torch.cuda.Event(enable_timing=True)
    decode_start = torch.cuda.Event(enable_timing=True)
    decode_end = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        prefill_start.record()
        model.generate(inputs, max_new_tokens=1, **gen_kwargs)
        prefill_end.record()

        decode_start.record()
        model.generate(inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
        decode_end.record()

    torch.cuda.synchronize()
    prefill_ms = prefill_start.elapsed_time(prefill_end)
    decode_ms = decode_start.elapsed_time(decode_end)
    return {
        "prefill_ms": round(prefill_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "ttft_ms": round(prefill_ms, 3),
        "itl_ms": round(decode_ms / max_new_tokens, 3) if max_new_tokens else 0,
        "max_new": max_new_tokens,
        "method": "cuda_events",
    }


def snapshot_memory(tag: str = "") -> dict:
    """
    Lightweight CUDA allocator snapshot (similar spirit to events).
    Captures allocated / reserved / peak bytes and OOM retry count.
    """
    if not torch.cuda.is_available():
        return {"tag": tag, "note": "no cuda"}
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    return {
        "tag": tag,
        "allocated_mb": round(stats.get("allocated_bytes.all.current", 0) / 1024**2, 2),
        "reserved_mb": round(stats.get("reserved_bytes.all.current", 0) / 1024**2, 2),
        "peak_allocated_mb": round(stats.get("allocated_bytes.all.peak", 0) / 1024**2, 2),
        "peak_reserved_mb": round(stats.get("reserved_bytes.all.peak", 0) / 1024**2, 2),
        "num_ooms": stats.get("num_ooms", 0),
        "num_alloc_retries": stats.get("num_alloc_retries", 0),
        "inactive_split_mb": round(stats.get("inactive_split_bytes.all.current", 0) / 1024**2, 2),
    }


def generate_with_events_and_memory(model, tokenizer, context_len: int, dtype: str,
                                    max_new_tokens: int = 32, **kwargs):
    """CUDA events + memory snapshots before/after."""
    before = snapshot_memory("before")
    timings = generate_with_events(model, tokenizer, context_len, dtype, max_new_tokens, **kwargs)
    after = snapshot_memory("after")
    return {
        "timings": timings,
        "memory_before": before,
        "memory_after": after,
        "delta_allocated_mb": round(after["allocated_mb"] - before["allocated_mb"], 2),
        "delta_reserved_mb": round(after["reserved_mb"] - before["reserved_mb"], 2),
    }


def vram_split(model, tokenizer, context_len: int = 512, dtype: str = "bf16",
               max_new_tokens: int = 16) -> dict:
    """
    Stepwise VRAM split at runtime.
    Returns weights, delta at prefill, delta at decode, reserved unused, inactive split.
    """
    if not torch.cuda.is_available():
        return {"note": "no cuda"}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = snapshot_memory("baseline")

    # Weights already loaded; re-snapshot
    after_load = snapshot_memory("after_load")
    weights_mb = max(0, after_load["allocated_mb"] - base["allocated_mb"])

    # Prefill
    generate_with_events(model, tokenizer, context_len, dtype, max_new_tokens=1)
    after_prefill = snapshot_memory("after_prefill")
    prefill_delta = max(0, after_prefill["allocated_mb"] - after_load["allocated_mb"])

    # Decode
    generate_with_events(model, tokenizer, context_len, dtype, max_new_tokens=max_new_tokens)
    after_decode = snapshot_memory("after_decode")
    decode_delta = max(0, after_decode["allocated_mb"] - after_prefill["allocated_mb"])

    reserved_unused = max(0, after_decode["reserved_mb"] - after_decode["allocated_mb"])
    return {
        "weights_mb": round(weights_mb, 2),
        "prefill_delta_mb": round(prefill_delta, 2),
        "decode_delta_mb": round(decode_delta, 2),
        "allocated_mb": after_decode["allocated_mb"],
        "reserved_mb": after_decode["reserved_mb"],
        "reserved_unused_mb": round(reserved_unused, 2),
        "inactive_split_mb": after_decode["inactive_split_mb"],
        "peak_allocated_mb": after_decode["peak_allocated_mb"],
        "context_len": context_len,
        "dtype": dtype,
    }
    """Return explicit TTFT and mean ITL (seconds)."""
    import time
    device = next(model.parameters()).device
    inputs = make_prompt(tokenizer, context_len, 1, device)
    # TTFT = time to first token
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(inputs, max_new_tokens=1, do_sample=False)
    ttft = time.perf_counter() - t0
    # Remaining tokens for ITL
    if max_new_tokens > 1:
        t1 = time.perf_counter()
        with torch.no_grad():
            model.generate(inputs, max_new_tokens=max_new_tokens, do_sample=False)
        total = time.perf_counter() - t1
        itl = total / max_new_tokens
    else:
        itl = ttft
    return {"ttft_s": round(ttft, 4), "itl_s": round(itl, 4), "max_new": max_new_tokens}