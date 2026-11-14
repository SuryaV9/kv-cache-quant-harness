"""Simple block-based (PagedAttention-style) KV cache accounting.

This does not replace the real attention kernel. It models:
- fixed-size block allocation
- fragmentation vs continuous allocation
- prefix block sharing
so you can measure memory efficiency claims in the stress harness.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import math

@dataclass
class BlockAllocator:
    block_size: int = 16          # tokens per block
    total_blocks: int = 1024      # simulated pool size
    allocated: Dict[int, int] = field(default_factory=dict)  # phys_id -> refcount
    next_phys: int = 0

    def allocate_blocks(self, num_tokens: int, share_prefix_blocks: int = 0) -> List[int]:
        """Return list of physical block IDs for a sequence.
        share_prefix_blocks: how many leading blocks are shared (copy-on-write).
        """
        needed = math.ceil(num_tokens / self.block_size)
        blocks = []
        # Shared prefix
        for i in range(min(share_prefix_blocks, needed)):
            # In a real system these would be existing IDs; here we simulate reuse
            phys = i % max(1, self.next_phys or 1)
            self.allocated[phys] = self.allocated.get(phys, 0) + 1
            blocks.append(phys)
        # New blocks
        for _ in range(needed - len(blocks)):
            phys = self.next_phys
            self.next_phys += 1
            self.allocated[phys] = 1
            blocks.append(phys)
        return blocks

    def memory_used_tokens(self) -> int:
        """Effective tokens stored (with sharing)."""
        return sum(self.allocated.values()) * self.block_size  # rough upper

    def fragmentation_waste(self, sequences: List[int]) -> float:
        """Approximate waste vs continuous allocation for a list of sequence lengths."""
        continuous = sum(sequences)
        paged = sum(math.ceil(s / self.block_size) * self.block_size for s in sequences)
        if continuous == 0:
            return 0.0
        return (paged - continuous) / continuous


def compare_continuous_vs_paged(seq_lengths: List[int], block_size: int = 16) -> dict:
    """Return a small report comparing continuous vs block allocation."""
    continuous_tokens = sum(seq_lengths)
    paged_tokens = sum(math.ceil(s / block_size) * block_size for s in seq_lengths)
    waste = (paged_tokens - continuous_tokens) / continuous_tokens if continuous_tokens else 0
    return {
        "num_sequences": len(seq_lengths),
        "continuous_tokens": continuous_tokens,
        "paged_tokens": paged_tokens,
        "block_size": block_size,
        "internal_fragmentation": round(waste, 4),
        "utilization": round(continuous_tokens / paged_tokens, 4) if paged_tokens else 1.0,
    }
