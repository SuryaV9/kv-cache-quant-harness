"""Model loading, generation, and precise timing helpers.

Public API
----------
load_model(model_id)
    Load any Hugging Face causal LM (Hub id or local path).

generate(...)
    Run ONE generation, with prefill / decode phase markers.

set_phase_hook(fn)
    Get a callback at each phase change (used by the background monitor).

generate_with_events(...)
    CUDA-event timing for prefill / decode / TTFT / ITL.

snapshot_memory(tag)
    torch.cuda.memory_stats() snapshot (allocated, reserved, peak, OOMs).

generate_with_events_and_memory(...)
    Combined timing + memory before/after.

vram_split(...)
    Weights vs prefill vs decode share of peak VRAM.
"""
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from config import QUANT_LEVELS

MB = 1024 ** 2

# Called with "prefill", "decode" or "idle" whenever generate() changes phase.
_PHASE_HOOK = None


def set_phase_hook(fn):
    """Register fn(phase_name) to be called at every phase change inside
    generate(). Pass None to remove it. stress_runner.py points this at
    BackgroundMonitor.mark_phase so power samples can be grouped by phase."""
    global _PHASE_HOOK
    _PHASE_HOOK = fn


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


def _gen_kwargs(dtype: str, max_new_tokens: int, cache_backend: str) -> dict:
    kwargs = {
        "max_new_tokens": max_new_tokens,
        # Always produce exactly max_new_tokens. Without this a run can stop
        # early at EOS, and then latency and tokens/sec are not comparable
        # between dtypes (sweep.py divides by max_new_tokens - 1).
        "min_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if dtype.lower() in QUANT_LEVELS:
        kwargs["cache_implementation"] = "quantized"
        kwargs["cache_config"] = {
            "backend": cache_backend,
            "nbits": QUANT_LEVELS[dtype.lower()],
        }
    return kwargs


class _PhaseMarker(LogitsProcessor):
    """Marks prefill and decode inside a single generate() call.

    generate() calls its logits processors once per step, right after that
    step's forward pass. The first call is therefore the moment prefill ends,
    so the marker closes the "prefill" range there and opens "decode". The
    logits are returned unchanged.

    Each phase is marked three ways:
      - an NVTX range (visible in Nsight Systems / Nsight Compute), CUDA only
      - a torch.profiler range (visible in the Chrome trace from profiler_export.py)
      - a call to the phase hook, if one is set (background monitor)
    """

    def __init__(self, on_cuda: bool, on_boundary=None):
        self.on_cuda = on_cuda
        self.on_boundary = on_boundary   # called once, when prefill has finished
        self._phase = None
        self._range = None

    def _enter(self, name: str):
        if self.on_cuda:
            torch.cuda.nvtx.range_push(name)
        self._range = torch.profiler.record_function(name)
        self._range.__enter__()
        self._phase = name
        if _PHASE_HOOK is not None:
            _PHASE_HOOK(name)

    def _exit(self):
        if self._phase is None:
            return
        self._range.__exit__(None, None, None)
        if self.on_cuda:
            torch.cuda.nvtx.range_pop()
        self._phase = None

    def start(self):
        self._enter("prefill")

    def __call__(self, input_ids, scores):
        if self._phase == "prefill":
            if self.on_cuda:
                # GPU work is asynchronous: wait for the prefill kernels to
                # finish so the boundary is where prefill really ends.
                torch.cuda.synchronize()
            if self.on_boundary is not None:
                self.on_boundary()
            self._exit()
            self._enter("decode")
        return scores

    def stop(self):
        self._exit()
        if _PHASE_HOOK is not None:
            _PHASE_HOOK("idle")


def generate(model, tokenizer, context_len: int, dtype: str, max_new_tokens: int,
             batch_size: int = 1, cache_backend: str = "hqq",
             mark_phases: bool = True):
    """Run one generation of exactly max_new_tokens tokens.

    With mark_phases=True the single run is split into "prefill" and "decode"
    ranges. (An earlier version marked the phases by running a prefill-only
    generation and then the full generation again, so every measured call
    paid for prefill twice.)
    """
    device = next(model.parameters()).device
    on_cuda = device.type == "cuda"
    inputs = make_prompt(tokenizer, context_len, batch_size, device)
    gen_kwargs = _gen_kwargs(dtype, max_new_tokens, cache_backend)

    with torch.no_grad():
        if not mark_phases:
            model.generate(inputs, **gen_kwargs)
            return

        marker = _PhaseMarker(on_cuda)
        if on_cuda:
            torch.cuda.nvtx.range_push(f"generate_{dtype}_ctx{context_len}")
        marker.start()
        try:
            model.generate(inputs, logits_processor=LogitsProcessorList([marker]),
                           **gen_kwargs)
            if on_cuda:
                torch.cuda.synchronize()   # decode range ends when the GPU is done
        finally:
            # Also runs on OOM, so the ranges stay balanced.
            marker.stop()
            if on_cuda:
                torch.cuda.nvtx.range_pop()


def generate_with_events(model, tokenizer, context_len: int, dtype: str,
                         max_new_tokens: int = 32, cache_backend: str = "hqq"):
    """
    Precise GPU-side timing using CUDA events, from a single generation.

    Three events are recorded: start, end of prefill (first token ready) and
    end. prefill_ms is start → first token (= TTFT). decode_ms is first token
    → end and covers the remaining max_new_tokens - 1 tokens, so
    itl_ms = decode_ms / (max_new_tokens - 1).
    """
    device = next(model.parameters()).device
    if device.type != "cuda":
        # Fallback for CPU
        return {"prefill_ms": 0, "decode_ms": 0, "ttft_ms": 0, "itl_ms": 0, "note": "cpu"}

    inputs = make_prompt(tokenizer, context_len, 1, device)
    gen_kwargs = _gen_kwargs(dtype, max_new_tokens, cache_backend)

    start = torch.cuda.Event(enable_timing=True)
    first_token = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    marker = _PhaseMarker(on_cuda=True, on_boundary=first_token.record)
    with torch.no_grad():
        torch.cuda.synchronize()
        start.record()
        marker.start()
        try:
            model.generate(inputs, logits_processor=LogitsProcessorList([marker]),
                           **gen_kwargs)
            end.record()
        finally:
            marker.stop()

    torch.cuda.synchronize()
    prefill_ms = start.elapsed_time(first_token)
    decode_ms = first_token.elapsed_time(end)
    decode_tokens = max(max_new_tokens - 1, 0)
    return {
        "prefill_ms": round(prefill_ms, 3),
        "decode_ms": round(decode_ms, 3),
        "ttft_ms": round(prefill_ms, 3),
        "itl_ms": round(decode_ms / decode_tokens, 3) if decode_tokens else 0,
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
        "allocated_mb": round(stats.get("allocated_bytes.all.current", 0) / MB, 2),
        "reserved_mb": round(stats.get("reserved_bytes.all.current", 0) / MB, 2),
        "peak_allocated_mb": round(stats.get("allocated_bytes.all.peak", 0) / MB, 2),
        "peak_reserved_mb": round(stats.get("reserved_bytes.all.peak", 0) / MB, 2),
        "num_ooms": stats.get("num_ooms", 0),
        "num_alloc_retries": stats.get("num_alloc_retries", 0),
        "inactive_split_mb": round(stats.get("inactive_split_bytes.all.current", 0) / MB, 2),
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
    How peak VRAM divides between weights, prefill and decode.

    weights_mb        allocated before any generation. Assumes this model is
                      the only thing the process has put on the GPU.
    prefill_delta_mb  peak during a 1-token generation, minus weights
                      (prompt activations + the KV cache for the prompt).
    decode_delta_mb   how much higher the peak goes when all max_new_tokens
                      are generated. Often ~0: the prefill activations are
                      usually the high-water mark.

    The deltas use the allocator's PEAK. Reading "allocated" after generate()
    returns does not work: by then the cache and activations are freed.
    """
    if not torch.cuda.is_available():
        return {"note": "no cuda"}

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    weights_mb = torch.cuda.memory_allocated() / MB

    def peak_during(n_new: int) -> float:
        torch.cuda.reset_peak_memory_stats()
        generate(model, tokenizer, context_len, dtype, max_new_tokens=n_new,
                 mark_phases=False)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / MB

    prefill_peak = peak_during(1)
    full_peak = peak_during(max_new_tokens)
    after = snapshot_memory("after_decode")

    return {
        "weights_mb": round(weights_mb, 2),
        "prefill_delta_mb": round(max(0.0, prefill_peak - weights_mb), 2),
        "decode_delta_mb": round(max(0.0, full_peak - prefill_peak), 2),
        "allocated_mb": after["allocated_mb"],
        "reserved_mb": after["reserved_mb"],
        "reserved_unused_mb": round(max(0.0, after["reserved_mb"] - after["allocated_mb"]), 2),
        "inactive_split_mb": after["inactive_split_mb"],
        "peak_allocated_mb": round(full_peak, 2),
        "context_len": context_len,
        "dtype": dtype,
    }
