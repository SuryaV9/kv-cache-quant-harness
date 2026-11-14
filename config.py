"""Configuration dataclasses for kv-cache-quant-harness.

Holds model ids, context lengths, dtypes, and claim definitions
used by the stress vectors and sweeps.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict

# dtype name -> KV-cache bit width. Any dtype string not listed here (e.g.
# "bf16") is treated as an unquantized, full-precision cache.
QUANT_LEVELS = {
    "int8": 8,
    "int4": 4,
}

@dataclass
class ExperimentConfig:
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    dtypes: list = None
    context_lengths: list = None
    batch_sizes: list = None
    max_new_tokens: int = 64
    cache_backend: str = "hqq"
    dry_run: bool = True
    measure_quality: bool = False
    needles: list = None
    n_warmup: int = 1
    n_trials: int = 3
    # New: stress vector mode
    stress_vector: Optional[str] = None  # name of vector from vectors/
    shared_prefix_tokens: int = 0        # for prefix-reuse stress

    def __post_init__(self):
        if self.dtypes is None:
            self.dtypes = ["bf16", "int8"]
        if self.context_lengths is None:
            self.context_lengths = [512, 2048]
        if self.batch_sizes is None:
            self.batch_sizes = [1]
        if self.n_warmup < 0:
            raise ValueError("n_warmup must be >= 0")
        if self.n_trials < 1:
            raise ValueError("n_trials must be >= 1")
