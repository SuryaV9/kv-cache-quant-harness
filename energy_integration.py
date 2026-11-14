"""Optional energy measurement helpers using the CLEAR-style GPUEnergyMeter.

Drop-in improvement over raw pynvml reads: handles warmup, repeated trials,
and short-kernel amplification so energy numbers are stable.

Usage in a notebook or script:
    from energy_integration import measure_generate_energy
    result = measure_generate_energy(model, tokenizer, prompt, nbits=8)
"""

from typing import Optional
import torch
from gpu_energy_meter import GPUEnergyMeter


def measure_generate_energy(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
    nbits: Optional[int] = None,
    num_trials: int = 5,
    repeat_count: int = 1,
):
    """
    Measure energy of one generate call.
    nbits=None → BF16; 8 or 4 → quantized KV cache.
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    def _run():
        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if nbits is not None:
            gen_kwargs["cache_implementation"] = "quantized"
            gen_kwargs["cache_config"] = {"backend": "hqq", "nbits": nbits}
        with torch.no_grad():
            model.generate(**inputs, **gen_kwargs)

    with GPUEnergyMeter() as meter:
        stats = meter.measure_function(
            _run,
            num_trials=num_trials,
            repeat_count=repeat_count,
            warmup=True,
        )
    return {
        "mean_mJ": stats["mean_mJ"],
        "std_mJ": stats["std_mJ"],
        "nbits": nbits,
        "trials": num_trials,
    }
