"""Stress vectors that re-evaluate published KV-cache enhancement claims.

Each vector encodes:
- the claim being tested
- paper-like (favorable) conditions
- stressed conditions that typically shrink or reverse the claimed gain
"""

from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class StressVector:
    name: str
    claim: str
    description: str
    model_id: str
    favorable: Dict[str, Any]   # conditions under which claim usually holds
    stressed: Dict[str, Any]    # conditions that expose limits
    quality_focus: str = "niah"  # niah | perplexity | both

# ── Example vectors targeting common published claims ────────────────────────

VECTORS = {
    "quant_quality_claim": StressVector(
        name="quant_quality_claim",
        claim="INT8/INT4 KV-cache has <1-2% quality drop vs BF16",
        description="Re-evaluates typical quantization quality claims under harder needles and longer contexts.",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        favorable={
            "dtypes": ["bf16", "int8", "int4"],
            "context_lengths": [1024, 2048],
            "batch_sizes": [1],
            "max_new_tokens": 32,
            "measure_quality": True,
        },
        stressed={
            "dtypes": ["bf16", "int8", "int4"],
            "context_lengths": [4096, 8192, 16384],
            "batch_sizes": [1, 2],
            "max_new_tokens": 64,
            "measure_quality": True,
            "needles_override": "hard",  # use reasoning-tier needles
        },
        quality_focus="niah",
    ),

    "prefix_caching_claim": StressVector(
        name="prefix_caching_claim",
        claim="Prefix / radix caching gives 3-10x lower TTFT on multi-turn or RAG workloads",
        description="Measures TTFT benefit of shared prefixes under stable vs rapidly changing prefixes.",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        favorable={
            "dtypes": ["bf16"],
            "context_lengths": [2048],
            "batch_sizes": [1],
            "shared_prefix_tokens": 1536,  # long stable system prompt
            "max_new_tokens": 32,
            "num_turns": 8,
            "prefix_stable": True,
        },
        stressed={
            "dtypes": ["bf16"],
            "context_lengths": [2048],
            "batch_sizes": [1],
            "shared_prefix_tokens": 512,
            "max_new_tokens": 32,
            "num_turns": 8,
            "prefix_stable": False,  # prefix changes every turn
        },
        quality_focus="none",
    ),

    "memory_crossover_claim": StressVector(
        name="memory_crossover_claim",
        claim="Quantized KV enables significantly longer context before OOM",
        description="Finds the actual context length where BF16 OOMs but INT8/INT4 still fit.",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        favorable={
            "dtypes": ["bf16", "int8", "int4"],
            "context_lengths": [2048, 4096, 8192],
            "batch_sizes": [1],
        },
        stressed={
            "dtypes": ["bf16", "int8", "int4"],
            "context_lengths": [8192, 16384, 32768],
            "batch_sizes": [1, 2, 4],
        },
        quality_focus="none",
    ),

    "paged_attention_claim": StressVector(
        name="paged_attention_claim",
        claim="Block-based paging (PagedAttention-style) reduces fragmentation from 60-80% waste to <4% and raises concurrency",
        description="Models continuous vs fixed-block allocation under mixed sequence lengths. Shows internal fragmentation and utilization.",
        model_id="Qwen/Qwen2.5-3B-Instruct",
        favorable={
            "seq_lengths": [512, 1024, 2048, 4096],
            "block_size": 16,
        },
        stressed={
            "seq_lengths": [100, 250, 380, 517, 733, 901, 1200, 1567, 2103, 2891, 3456, 4123],
            "block_size": 16,
        },
        quality_focus="none",
    ),
}

def get_vector(name: str) -> StressVector:
    if name not in VECTORS:
        raise KeyError(f"Unknown stress vector '{name}'. Available: {list(VECTORS)}")
    return VECTORS[name]

def list_vectors() -> List[str]:
    return list(VECTORS.keys())
